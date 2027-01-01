/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The utility layer: allocation, array constructors and reductions, the ASCII
 * scanner, checksums, the PRNG, the generated sorts and the timer.
 *
 * Small pieces, but everything above them is built on the guarantees they
 * make -- alignment, an exact endpoint, a reproducible draw, a checksum that
 * matches other tools' -- and those guarantees are the thing worth pinning
 * down here. Where a property is what makes the function worth calling at all
 * (calloc's overflow check, sum's independence from the thread count), it gets
 * a test of its own rather than being assumed.
 */

#include "core/settings_internal.h"
#include "core/threads_internal.h"
#include "sif/core/macros.h"
#include "sif/core/settings.h"
#include "sif/core/system.h"
#include "sif/utils/align.h"
#include "sif/utils/array.h"
#include "sif/utils/crc32.h"
#include "sif/utils/random.h"
#include "sif/utils/sort.h"
#include "sif/utils/timer.h"

#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _OPENMP
#  include <omp.h>
#endif

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "test_util.h"

static int failures = 0;

#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: ");                                                      \
      printf(__VA_ARGS__);                                                     \
      printf("\n");                                                            \
      failures++;                                                              \
    }                                                                          \
  } while (0)

/* Sorts used by the sort tests. Defined at file scope, which is the only
 * place the macro may appear. */
SIF_DEFINE_QUICKSORT(sort_real_asc, sif_real, a < b)
SIF_DEFINE_QUICKSORT(sort_real_desc, sif_real, a > b)

/* A key with a payload that tells equal keys apart, so the tests can see where
 * each tie landed and not only that the keys are in order. */
typedef struct {
  sif_real key;
  uint32_t id;
} keyed_t;
SIF_DEFINE_QUICKSORT(sort_keyed, keyed_t, a.key < b.key)
SIF_DEFINE_QUICKSORT_PARALLEL(sort_keyed_par, keyed_t, a.key < b.key)

static void test_align(void) {
  printf("aligned allocation\n");

  void* p = sif_malloc_aligned(1);
  CHECK(p != NULL, "one-byte allocation failed");
  CHECK(((uintptr_t)p % SIF_CACHE_LINE) == 0,
    "block is not cache-line aligned (%p)", p);
  sif_free_aligned(p);

  /* Zero is not an error, but there is nothing to hand back either. */
  CHECK(sif_malloc_aligned(0) == NULL, "a zero-byte request should be NULL");

  sif_real* z = sif_calloc_aligned(64, sizeof(sif_real));
  CHECK(z != NULL, "calloc failed");
  if (z) {
    int all_zero = 1;
    for (int i = 0; i < 64; i++)
      if (z[i] != (sif_real)0.0)
        all_zero = 0;
    CHECK(all_zero, "calloc did not zero the block");
    sif_free_aligned(z);
  }

  /* The whole reason to call the calloc form: a product that wraps must be
   * refused, not turned into a small block every later write runs off. */
  CHECK(sif_calloc_aligned(SIZE_MAX / 2 + 1, 4) == NULL,
    "an overflowing element count should be refused");
  CHECK(sif_calloc_aligned(SIZE_MAX, SIZE_MAX) == NULL,
    "an overflowing product should be refused");

  /* Likewise the round-up to a whole cache line, which wraps near SIZE_MAX
   * and would ask the allocator for a handful of bytes. */
  CHECK(sif_malloc_aligned(SIZE_MAX) == NULL,
    "a request that cannot be rounded up should be refused");

  /* realloc keeps the old contents up to the shorter of the two lengths. */
  uint32_t* r = sif_malloc_aligned(4 * sizeof(uint32_t));
  CHECK(r != NULL, "realloc setup allocation failed");
  if (r) {
    for (uint32_t i = 0; i < 4; i++)
      r[i] = i + 1;

    r = sif_realloc_aligned(r, 4 * sizeof(uint32_t), 8 * sizeof(uint32_t));
    CHECK(r != NULL, "grow failed");
    if (r) {
      CHECK(r[0] == 1 && r[3] == 4, "grow lost the contents");
      CHECK(((uintptr_t)r % SIF_CACHE_LINE) == 0, "grown block lost alignment");

      r = sif_realloc_aligned(r, 8 * sizeof(uint32_t), 2 * sizeof(uint32_t));
      CHECK(r != NULL && r[0] == 1 && r[1] == 2, "shrink lost the head");
    }
    CHECK(sif_realloc_aligned(r, 2 * sizeof(uint32_t), 0) == NULL,
      "resizing to zero should free and return NULL");
  }

  sif_free_aligned(NULL); /* must be accepted */
}

static void test_array_construction(void) {
  printf("array constructors\n");

  sif_real* a = sif_array_ones(10);
  CHECK(a != NULL && a[0] == (sif_real)1.0 && a[9] == (sif_real)1.0,
    "ones did not fill");
  sif_free_aligned(a);

  a = sif_array_full(10, (sif_real)-2.5);
  CHECK(a != NULL && a[7] == (sif_real)-2.5, "full did not fill");
  sif_free_aligned(a);

  a = sif_array_zeros(10);
  CHECK(a != NULL && a[0] == (sif_real)0.0 && a[9] == (sif_real)0.0,
    "zeros did not zero");
  sif_free_aligned(a);

  CHECK(sif_array_zeros(0) == NULL, "a zero-length array should be NULL");
  CHECK(sif_array_ones(0) == NULL, "a zero-length array should be NULL");

  /* Both endpoints land exactly. Callers use these as bin edges and compare
   * against the last one, so an accumulated final element would put a value
   * on the wrong side of the top bin. */
  a = sif_array_linspace((sif_real)0.0, (sif_real)1.0, 11);
  CHECK(a != NULL, "linspace failed");
  if (a) {
    CHECK(a[0] == (sif_real)0.0, "linspace start is %g, not 0", (double)a[0]);
    CHECK(a[10] == (sif_real)1.0, "linspace stop is %g, not 1", (double)a[10]);
    CHECK(SIF_REAL_ABS(a[5] - (sif_real)0.5) < (sif_real)1e-6,
      "linspace midpoint is %g, not 0.5", (double)a[5]);
    sif_free_aligned(a);
  }

  a = sif_array_linspace((sif_real)3.0, (sif_real)4.0, 1);
  CHECK(a != NULL && a[0] == (sif_real)3.0, "linspace of 1 should be {start}");
  sif_free_aligned(a);

  /* logspace spaces the exponents, so the endpoints are powers of the base. */
  a = sif_array_logspace((sif_real)0.0, (sif_real)3.0, 4, (sif_real)10.0);
  CHECK(a != NULL, "logspace failed");
  if (a) {
    CHECK(SIF_REAL_ABS(a[0] - (sif_real)1.0) < (sif_real)1e-5,
      "logspace start is %g, not 1", (double)a[0]);
    CHECK(SIF_REAL_ABS(a[3] - (sif_real)1000.0) < (sif_real)1e-2,
      "logspace stop is %g, not 1000", (double)a[3]);
    sif_free_aligned(a);
  }
}

static void test_array_arange(void) {
  printf("arange\n");

  uint64_t n = 12345;
  sif_real* a =
    sif_array_arange((sif_real)0.0, (sif_real)10.0, (sif_real)2.0, &n);
  CHECK(a != NULL, "arange failed");
  CHECK(
    n == 5, "arange produced %llu elements, expected 5", (unsigned long long)n);
  if (a)
    CHECK(a[0] == (sif_real)0.0 && a[4] == (sif_real)8.0,
      "arange values are wrong (%g .. %g)", (double)a[0], (double)a[4]);
  sif_free_aligned(a);

  /* A descending range needs a negative step, and vice versa. */
  n = 12345;
  a = sif_array_arange((sif_real)5.0, (sif_real)0.0, (sif_real)-1.0, &n);
  CHECK(a != NULL && n == 5, "descending arange produced %llu elements",
    (unsigned long long)n);
  if (a)
    CHECK(a[4] == (sif_real)1.0, "descending arange ends at %g, not 1",
      (double)a[4]);
  sif_free_aligned(a);

  /* Every rejection must leave out_size at 0. A caller loops over that count,
   * so a stale value beside a NULL pointer is worse than no value at all. */
  n = 12345;
  CHECK(
    sif_array_arange((sif_real)0.0, (sif_real)1.0, (sif_real)0.0, &n) == NULL,
    "a zero step should be refused");
  CHECK(n == 0, "a zero step left out_size at %llu", (unsigned long long)n);

  n = 12345;
  CHECK(
    sif_array_arange((sif_real)5.0, (sif_real)0.0, (sif_real)1.0, &n) == NULL,
    "an empty range should be refused");
  CHECK(n == 0, "an empty range left out_size at %llu", (unsigned long long)n);

  /* A step this small makes the element count exceed what a uint64_t holds.
   * The cast is undefined, not merely wrong, so the count is bounded first. */
  n = 12345;
  CHECK(sif_array_arange((sif_real)0.0, (sif_real)1e30, (sif_real)1e-30, &n) ==
          NULL,
    "an unrepresentable element count should be refused");
  CHECK(
    n == 0, "a rejected count left out_size at %llu", (unsigned long long)n);
}

static void test_array_reductions(void) {
  printf("array reductions\n");

  const uint64_t n = 1000;
  sif_real* a = sif_malloc_aligned(n * sizeof(sif_real));
  CHECK(a != NULL, "reduction setup allocation failed");
  if (!a)
    return;

  /* 0 + 1 + ... + 999 = 499500, exact in both precisions. */
  for (uint64_t i = 0; i < n; i++)
    a[i] = (sif_real)i;

  CHECK(sif_array_sum(a, n) == (sif_real)499500.0, "sum is %g, not 499500",
    (double)sif_array_sum(a, n));
  CHECK(sif_array_min(a, n) == (sif_real)0.0, "min is %g, not 0",
    (double)sif_array_min(a, n));
  CHECK(sif_array_max(a, n) == (sif_real)999.0, "max is %g, not 999",
    (double)sif_array_max(a, n));

  /* Fewer elements than blocks: most blocks are empty and must contribute
   * their identity rather than a stray zero. */
  CHECK(sif_array_sum(a, 3) == (sif_real)3.0, "sum of the first 3 is %g, not 3",
    (double)sif_array_sum(a, 3));
  CHECK(sif_array_max(a, 3) == (sif_real)2.0, "max of the first 3 is %g, not 2",
    (double)sif_array_max(a, 3));
  CHECK(sif_array_min(a, 1) == (sif_real)0.0, "min of one element is wrong");

  CHECK(sif_array_sum(NULL, 10) == (sif_real)0.0, "sum of NULL should be 0");
  CHECK(sif_array_sum(a, 0) == (sif_real)0.0, "sum of nothing should be 0");
  CHECK(sif_array_min(NULL, 10) == (sif_real)0.0, "min of NULL should be 0");
  CHECK(sif_array_max(a, 0) == (sif_real)0.0, "max of nothing should be 0");

  sif_free_aligned(a);
}

static void test_array_sum_is_stable(void) {
  printf("sum does not depend on the thread count\n");

  /* One large term followed by many small ones. A sif_real accumulator in a
   * single-precision build stops moving here -- one ulp at 1e8 is 8.0, so
   * adding 1.0 changes nothing -- and returns 1e8 instead of 1.01e8. The
   * block sums are accumulated in double precisely so this does not happen. */
  const uint64_t n = 1000001;
  sif_real* a = sif_malloc_aligned(n * sizeof(sif_real));
  CHECK(a != NULL, "stability setup allocation failed");
  if (!a)
    return;

  a[0] = (sif_real)1e8;
  for (uint64_t i = 1; i < n; i++)
    a[i] = (sif_real)1.0;

  const double expected = 1e8 + 1e6;
  const double got = (double)sif_array_sum(a, n);
  CHECK(fabs(got - expected) < 1.0,
    "sum lost the small terms: %.1f, expected %.1f", got, expected);

#ifdef _OPENMP
  /* The partition is a property of the array, not of the machine, so the same
   * input must give the same bits however many threads run over it. */
  const int saved = omp_get_max_threads();

  omp_set_num_threads(1);
  const sif_real one_thread = sif_array_sum(a, n);

  omp_set_num_threads(7);
  const sif_real seven_threads = sif_array_sum(a, n);

  omp_set_num_threads(saved);
  const sif_real restored = sif_array_sum(a, n);

  CHECK(one_thread == seven_threads, "1 thread gives %.1f, 7 threads give %.1f",
    (double)one_thread, (double)seven_threads);
  CHECK(one_thread == restored, "the sum moved again at %d threads", saved);
#endif

  sif_free_aligned(a);
}

static void test_crc32(void) {
  printf("crc32\n");

  /* The check value every CRC-32 implementation publishes for this input. It
   * is here so a file sif writes can be verified with zlib, gzip or python's
   * binascii and agree. */
  const char* check = "123456789";
  CHECK(sif_crc32(check, 9) == 0xCBF43926u,
    "crc32(\"123456789\") is %08x, expected cbf43926", sif_crc32(check, 9));

  /* Folding two buffers must equal checksumming their concatenation: the
   * binary writers rely on it, since a field's blocks are separate
   * allocations but one payload. */
  uint32_t running = SIF_CRC32_INIT;
  running = sif_crc32_update(running, "12345", 5);
  running = sif_crc32_update(running, "6789", 4);
  CHECK(sif_crc32_final(running) == 0xCBF43926u,
    "a chained checksum differs from the one-shot one");

  /* The initial and final complements are what make length matter; without
   * them a run of zeros would checksum to zero however long it was. */
  const uint8_t zeros[8] = {0};
  CHECK(sif_crc32(zeros, 4) != sif_crc32(zeros, 8),
    "four and eight zero bytes checksum the same");

  CHECK(sif_crc32(NULL, 0) == 0, "an empty buffer should checksum to 0");
}

static void test_random(void) {
  printf("prng\n");

  sif_prng_state_t a, b;
  sif_prng_init(&a, 12345);
  sif_prng_init(&b, 12345);

  /* Reproducible from the seed alone: a run that reports a seed has to be
   * repeatable from it. */
  int identical = 1;
  for (int i = 0; i < 64; i++)
    if (sif_prng_next_u64(&a) != sif_prng_next_u64(&b))
      identical = 0;
  CHECK(identical, "two states seeded alike diverged");

  sif_prng_init(&b, 12346);
  CHECK(sif_prng_next_u64(&a) != sif_prng_next_u64(&b),
    "adjacent seeds produced the same first draw");

  /* [0, 1), both ends meant literally. */
  sif_prng_init(&a, 7);
  int in_range = 1;
  for (int i = 0; i < 10000; i++) {
    const double u = sif_prng_next_double(&a);
    if (!(u >= 0.0 && u < 1.0))
      in_range = 0;
  }
  CHECK(in_range, "a double draw fell outside [0, 1)");

  sif_prng_init(&a, 7);
  in_range = 1;
  for (int i = 0; i < 10000; i++) {
    const sif_real u = sif_prng_next_real(&a);
    if (!(u >= (sif_real)0.0 && u < (sif_real)1.0))
      in_range = 0;
  }
  CHECK(in_range, "a sif_real draw fell outside [0, 1)");

  /* Box-Muller over enough pairs to place the mean and variance loosely. This
   * is a smoke test for the transform, not a test of the generator. */
  sif_prng_init(&a, 99);
  double mean = 0.0, mean_sq = 0.0;
  const int n_pairs = 50000;
  for (int i = 0; i < n_pairs; i++) {
    double z0, z1;
    sif_prng_next_gaussian_pair(&a, &z0, &z1);
    mean += z0 + z1;
    mean_sq += z0 * z0 + z1 * z1;
  }
  mean /= (2 * n_pairs);
  mean_sq /= (2 * n_pairs);

  CHECK(mean > -0.02 && mean < 0.02, "gaussian mean is %.4f, not ~0", mean);
  CHECK(mean_sq > 0.97 && mean_sq < 1.03, "gaussian variance is %.4f, not ~1",
    mean_sq);
}

static void test_sort(void) {
  printf("generated quicksort\n");

  /* Ties on purpose: the partition is three-way so that runs of equal keys
   * are placed in one pass, and radius arrays are full of them. */
  sif_real values[] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 5, 5, 0, 5};
  const uint64_t n = sizeof(values) / sizeof(values[0]);

  sif_real work[15];
  memcpy(work, values, sizeof(values));
  sort_real_asc(work, n);

  int ordered = 1;
  for (uint64_t i = 1; i < n; i++)
    if (work[i] < work[i - 1])
      ordered = 0;
  CHECK(ordered, "ascending sort left the array out of order");
  CHECK(work[0] == (sif_real)0.0 && work[n - 1] == (sif_real)9.0,
    "ascending sort ends are %g .. %g, expected 0 .. 9", (double)work[0],
    (double)work[n - 1]);

  /* Already sorted, which the middle-element pivot makes the good case. */
  sort_real_asc(work, n);
  CHECK(work[0] == (sif_real)0.0 && work[n - 1] == (sif_real)9.0,
    "re-sorting a sorted array changed it");

  memcpy(work, values, sizeof(values));
  sort_real_desc(work, n);
  ordered = 1;
  for (uint64_t i = 1; i < n; i++)
    if (work[i] > work[i - 1])
      ordered = 0;
  CHECK(ordered, "descending sort left the array out of order");
  CHECK(work[0] == (sif_real)9.0, "descending sort starts at %g, not 9",
    (double)work[0]);

  /* Degenerate lengths must be no-ops rather than reading arr[-1]. */
  sif_real one = (sif_real)42.0;
  sort_real_asc(&one, 1);
  sort_real_asc(&one, 0);
  CHECK(one == (sif_real)42.0, "sorting one element changed it");
}

/* The parallel sort has to leave every element where the serial one does,
 * equal keys included: the finders take candidates in this order, and which
 * of two equally deep cells comes first can decide a void. */
static void test_sort_parallel(void) {
  printf("parallel quicksort: the serial permutation\n");

  const uint64_t n = SIF_TEST_SCALE(2000000);
  keyed_t* serial = malloc(n * sizeof(*serial));
  keyed_t* parallel = malloc(n * sizeof(*parallel));
  if (!serial || !parallel) {
    CHECK(0, "out of memory for %llu keys", (unsigned long long)n);
    free(serial);
    free(parallel);
    return;
  }

  /* A thousand distinct keys over two million entries: ties everywhere. */
  uint64_t state = 12345;
  for (uint64_t i = 0; i < n; i++) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    serial[i].key = (sif_real)((state >> 33) % 1000);
    serial[i].id = (uint32_t)i;
  }
  memcpy(parallel, serial, n * sizeof(*serial));

  sort_keyed(serial, n);
  sort_keyed_par(parallel, n);

  uint64_t first_diff = n;
  for (uint64_t i = 0; i < n && first_diff == n; i++)
    if (serial[i].id != parallel[i].id || serial[i].key != parallel[i].key)
      first_diff = i;
  CHECK(first_diff == n,
    "parallel sort differs from the serial one at %llu of %llu",
    (unsigned long long)first_diff, (unsigned long long)n);

  int ordered = 1;
  for (uint64_t i = 1; i < n; i++)
    if (parallel[i].key < parallel[i - 1].key)
      ordered = 0;
  CHECK(ordered, "parallel sort left the array out of order");

  /* Short enough to stay on one thread, and degenerate lengths. */
  keyed_t few[3] = {{2, 0}, {1, 1}, {2, 2}};
  sort_keyed_par(few, 3);
  CHECK(few[0].key == 1 && few[1].key == 2 && few[2].key == 2,
    "parallel sort of three keys is out of order");
  sort_keyed_par(few, 0);

  free(serial);
  free(parallel);
}

static void test_timer(void) {
  printf("timer\n");

  sif_timer_t t;
  CHECK(sif_timer_start(&t) == SIF_OK, "start failed");

  /* Something the optimiser cannot discard, so the interval is real. */
  volatile double spin = 0.0;
  for (int i = 0; i < 2000000; i++)
    spin += (double)i;

  CHECK(sif_timer_stop(&t) == SIF_OK, "stop failed");

  const double ms = sif_timer_elapsed_ms(&t);
  CHECK(ms >= 0.0, "elapsed time came back negative (%g ms)", ms);
  CHECK(ms < 60000.0, "elapsed time is implausible (%g ms)", ms);

  CHECK(sif_timer_elapsed_ms(NULL) == -1.0, "a NULL timer should report -1.0");
  CHECK(sif_timer_start(NULL) == SIF_ERR_INVALID, "NULL start accepted");
  CHECK(sif_timer_stop(NULL) == SIF_ERR_INVALID, "NULL stop accepted");
}

/* @p path's text into @p out, empty if it cannot be read. */
static void read_text(const char* path, char* out, size_t size) {
  out[0] = '\0';
  FILE* f = fopen(path, "r");
  if (!f)
    return;
  const size_t n = fread(out, 1, size - 1, f);
  out[n] = '\0';
  fclose(f);
}

/* Whether the file holds @p line as a line of its own. */
static int file_has_line(const char* text, const char* line) {
  const size_t n = strlen(line);
  for (const char* p = strstr(text, line); p; p = strstr(p + 1, line))
    if ((p == text || p[-1] == '\n') && (p[n] == '\n' || p[n] == '\0'))
      return 1;
  return 0;
}

/* A missing file is there after the first use, with no finalise. */
static void test_settings_first_use(void) {
  printf("settings on first use\n");

  const char* home = "sif_first_use_test";
  char cfg[128];
  snprintf(cfg, sizeof(cfg), "%s/config", home);

  sif_system_finalise();
  remove(cfg);
  setenv("SIF_HOME", home, 1);
  CHECK(sif_setting_get("fft_tuning_max_gib", NULL) != NULL, "load failed");
  struct stat st;
  CHECK(stat(cfg, &st) == 0, "%s: not written on first use", cfg);
  sif_system_finalise();
  unsetenv("SIF_HOME");
}

/*
 * The settings end to end: what a write refuses, the order the layers win in,
 * what the typed readers do with a bad value, and the file a run leaves. In a
 * SIF_HOME of its own, so the file read and written is this test's.
 */
static void test_settings(void) {
  printf("settings\n");

  const char* home = "sif_settings_test";
  char cfg[128];
  snprintf(cfg, sizeof(cfg), "%s/config", home);

  sif_system_finalise();
  mkdir(home, 0777);
  FILE* f = fopen(cfg, "w");
  CHECK(f != NULL, "cannot write %s", cfg);
  if (!f)
    return;
  fprintf(f, "fft_tuning_max_gib = 8\n"
             "cic_tile_particles = lots\n"
             "from_the_future = 1\n"
             "grid_cache_enabled = 1\n"
             "pk_cache_directory = $SIF_TEST_UNSET_VAR/cache\n");
  fclose(f);

  setenv("SIF_HOME", home, 1);
  setenv("SIF_PK_CACHE_ENABLED", "no", 1);
  unsetenv("SIF_TEST_UNSET_VAR");
  CHECK(sif_setting_set("log_level", "warning") == SIF_OK, "load failed");

  /* Each layer, and a bad value in one. */
  CHECK(sif__setting_number("fft_tuning_max_gib") == 8.0,
    "the file's fft_tuning_max_gib should read as 8, not %g",
    sif__setting_number("fft_tuning_max_gib"));
  CHECK(sif__setting_number("cic_tile_particles") ==
          strtod(SIF__CIC_TILE_PARTICLES_DEFAULT, NULL),
    "a malformed cic_tile_particles should read as the default");
  CHECK(!sif__setting_flag("pk_cache_enabled"),
    "SIF_PK_CACHE_ENABLED=no should turn the cache off");
  CHECK(strcmp(sif_setting_get("grid_cache_enabled", "fallback"), "fallback") ==
          0,
    "a retired key should read as the fallback");
  /* $SIF_HOME is the settings directory made absolute, so a later chdir
   * does not move it. */
  char abs_home[PATH_MAX];
  CHECK(realpath(home, abs_home) != NULL, "realpath(%s) failed", home);
  char wisdom[PATH_MAX + 16];
  snprintf(wisdom, sizeof(wisdom), "%s/wisdoms", abs_home);
  CHECK(strcmp(sif_setting_get("fft_wisdom_dir", NULL), wisdom) == 0,
    "$SIF_HOME should expand to the absolute settings directory, got '%s'",
    sif_setting_get("fft_wisdom_dir", NULL));

  /* A path naming an unset variable is refused, not read as "/cache". */
  char dir[SIF__SETTING_CAP] = "unchanged";
  CHECK(sif__setting_directory("pk_cache_directory", dir, sizeof(dir)) ==
          SIF_ERR_INVALID,
    "a path with an unset variable should be SIF_ERR_INVALID");
  CHECK(dir[0] == '\0', "a refused path should come back empty");

  /* What a write refuses. */
  CHECK(sif_setting_set(NULL, "x") == SIF_ERR_INVALID,
    "a NULL key should be SIF_ERR_INVALID");
  CHECK(sif_setting_save("fft_tuning_max_gib", NULL) == SIF_ERR_INVALID,
    "a NULL value should be SIF_ERR_INVALID");
  CHECK(sif_setting_set("fft_tuning_max_gb", "2") == SIF_ERR_INVALID,
    "a misspelt key should be SIF_ERR_INVALID");
  CHECK(sif_setting_set("from_the_future", "2") == SIF_ERR_INVALID,
    "a key the file held but sif does not know should be SIF_ERR_INVALID");
  CHECK(sif_setting_get("from_the_future", "fallback") != NULL &&
          strcmp(sif_setting_get("from_the_future", "fallback"), "fallback") ==
            0,
    "a key sif does not know should read as the fallback");
  CHECK(sif_setting_set("fft_tuning_max_gib", "x\ny") == SIF_ERR_INVALID,
    "a value with a newline should be SIF_ERR_INVALID");
  CHECK(sif_setting_set("fft_tuning_max_gib", "-1") == SIF_ERR_INVALID,
    "a number below the minimum should be SIF_ERR_INVALID");
  CHECK(sif_setting_set("cic_tile_particles", "inf") == SIF_ERR_INVALID &&
          sif_setting_set("cic_tile_particles", "1e30") == SIF_ERR_INVALID &&
          sif_setting_set("cic_tile_particles", "nan") == SIF_ERR_INVALID,
    "a number no count can hold should be SIF_ERR_INVALID");
  char long_value[300];
  memset(long_value, 'a', sizeof(long_value) - 1);
  long_value[sizeof(long_value) - 1] = '\0';
  CHECK(
    sif_setting_set("scratch_directory", long_value) == SIF_ERR_INVALID,
    "a value longer than the table holds should be SIF_ERR_INVALID");
  CHECK(sif_setting_set("pk_cache_enabled", "maybe") ==
          SIF_ERR_INVALID,
    "a flag that is not one should be SIF_ERR_INVALID");
  CHECK(sif__setting_number("fft_tuning_max_gib") == 8.0,
    "a refused write should leave the setting unchanged");

  /* Precedence: this process's value over the environment over the file. */
  CHECK(sif_setting_save("pk_cache_enabled", "1") == SIF_OK, "set failed");
  CHECK(!sif__setting_flag("pk_cache_enabled"),
    "the environment should still win over the file");
  CHECK(sif_setting_set("pk_cache_enabled", "on") == SIF_OK,
    "override failed");
  CHECK(sif__setting_flag("pk_cache_enabled"),
    "an override should win over the environment");
  CHECK(sif_setting_set("pk_cache_enabled", NULL) == SIF_OK,
    "clearing the override failed");
  CHECK(!sif__setting_flag("pk_cache_enabled"),
    "a cleared override should give the environment back");

  CHECK(sif_setting_set("fft_tuning_max_gib", "2") == SIF_OK,
    "override failed");
  CHECK(sif_setting_save("fft_tuning_max_gib", "4") == SIF_OK, "set failed");
  CHECK(sif__setting_number("fft_tuning_max_gib") == 2.0,
    "this process's value should win over a later save");
  CHECK(sif_setting_set("fft_tuning_max_gib", NULL) == SIF_OK,
    "clearing the override failed");
  CHECK(sif__setting_number("fft_tuning_max_gib") == 4.0,
    "with no value for this process, the saved one should read");

  /* Saved at once, not at finalise. */
  char now[4096] = {0};
  f = fopen(cfg, "r");
  if (f) {
    size_t n = fread(now, 1, sizeof(now) - 1, f);
    now[n] = '\0';
    fclose(f);
  }
  CHECK(file_has_line(now, "fft_tuning_max_gib = 4"),
    "sif_setting_save() should write the file before it returns");

  /* A directory is created where it is read. */
  /* A value that only outgrows the table once expanded is refused where it
   * is read, not cut short into another directory. */
  setenv("SIF_TEST_LONG", long_value, 1);
  CHECK(
    sif_setting_set("pk_cache_directory", "$SIF_TEST_LONG/x") == SIF_OK,
    "override failed");
  CHECK(sif__setting_directory("pk_cache_directory", dir, sizeof(dir)) ==
          SIF_ERR_INVALID,
    "a path truncated by its expansion should be SIF_ERR_INVALID");
  unsetenv("SIF_TEST_LONG");

  char made[PATH_MAX + 16];
  snprintf(made, sizeof(made), "%s/made/here", abs_home);
  CHECK(sif_setting_set("pk_cache_directory", "$SIF_HOME/made/here") ==
          SIF_OK,
    "override failed");
  CHECK(sif__setting_directory("pk_cache_directory", dir, sizeof(dir)) ==
          SIF_OK,
    "a usable directory setting should read");
  CHECK(strcmp(dir, made) == 0, "the directory should be '%s', got '%s'",
    made, dir);
  struct stat st;
  CHECK(stat(made, &st) == 0 && S_ISDIR(st.st_mode),
    "the directory should have been created");

  sif_system_finalise();
  unsetenv("SIF_HOME");
  unsetenv("SIF_PK_CACHE_ENABLED");

  /* The file: what was set, as written; not what was overridden; the defaults
   * commented out; and the key sif does not know, kept. */
  char text[4096] = {0};
  f = fopen(cfg, "r");
  CHECK(f != NULL, "%s: not there after finalise", cfg);
  if (f) {
    size_t n = fread(text, 1, sizeof(text) - 1, f);
    text[n] = '\0';
    fclose(f);
  }
  CHECK(file_has_line(text, "fft_tuning_max_gib = 4"),
    "the set fft_tuning_max_gib should be saved");
  CHECK(file_has_line(text, "pk_cache_enabled = 1"),
    "the set pk_cache_enabled should be saved");
  CHECK(file_has_line(text, "pk_cache_directory = $SIF_TEST_UNSET_VAR/cache"),
    "the file's own value should be saved as written, not the override");
  CHECK(file_has_line(text, "# fft_wisdom_dir = $SIF_HOME/wisdoms"),
    "a setting at its default should be saved commented out");
  CHECK(file_has_line(text, "from_the_future = 1"),
    "a key sif does not know, perhaps a newer sif's, should be kept");
  CHECK(file_has_line(text, "# grid_cache_enabled = 1  # no longer a setting: "
                            "the grid cache was removed"),
    "a retired key should be kept commented out, saying why");

  /* A file there but unreadable is left alone, not replaced by the defaults
   * on the way out. */
  chmod(cfg, 0);
  if (access(cfg, R_OK) != 0) { /* root reads it regardless */
    setenv("SIF_HOME", home, 1);
    CHECK(sif_setting_set("log_level", "warning") == SIF_OK, "load failed");
    CHECK(sif__setting_number("fft_tuning_max_gib") ==
            strtod(SIF__FFT_TUNING_MAX_GIB_DEFAULT, NULL),
      "an unreadable file should leave the defaults");
    CHECK(sif_setting_save("fft_tuning_max_gib", "9") == SIF_OK, "set failed");
    sif_system_finalise();
    unsetenv("SIF_HOME");
    chmod(cfg, 0644);
    f = fopen(cfg, "r");
    char again[4096] = {0};
    if (f) {
      size_t n = fread(again, 1, sizeof(again) - 1, f);
      again[n] = '\0';
      fclose(f);
    }
    CHECK(strcmp(again, text) == 0, "an unreadable settings file was replaced");
  }
  chmod(cfg, 0644);

  remove(cfg);
  rmdir(made);
  snprintf(made, sizeof(made), "%s/made", home);
  rmdir(made);
  rmdir(wisdom);
  rmdir(home);

  CHECK(test_configure("warning", false) == 0, "settings refused");
  printf("  ok\n");
}

/* sif_setting_check() judges as a write would, without changing anything. */
static void test_setting_check(void) {
  printf("setting check\n");

  char why[512];
  CHECK(
    sif_setting_check("fft_tuning_max_gib", "4", why, sizeof(why)) == SIF_OK &&
      why[0] == '\0',
    "a good value should pass, with no reason");
  /* A misspelt key is refused with the keys close to it: one edit away,
   * case and '-' aside, or starting with it; with none close, all of them. A
   * retired key says why it went. */
  static const struct {
    const char* key;
    const char* reason;
  } unknown[] = {
    {"fft_tuning_max_gb",
      "not a setting; did you mean fft_tuning_max_gib?"},
    {"thread", "not a setting; did you mean threads?"},
    {"THREADS", "not a setting; did you mean threads?"},
    {"fft-tuning-max-gib",
      "not a setting; did you mean fft_tuning_max_gib?"},
    {"log_levle", "not a setting; did you mean log_level?"},
    {"pk_cache",
      "not a setting; did you mean pk_cache_directory or pk_cache_enabled?"},
    {"grid_cache_enabled",
      "no longer a setting (the grid cache was removed)"},
  };
  for (size_t i = 0; i < sizeof(unknown) / sizeof(unknown[0]); i++) {
    CHECK(sif_setting_check(unknown[i].key, "4", why, sizeof(why)) ==
              SIF_ERR_INVALID &&
            strcmp(why, unknown[i].reason) == 0,
      "%s: '%s', expected '%s'", unknown[i].key, why, unknown[i].reason);
  }
  CHECK(sif_setting_check("xyz", "4", why, sizeof(why)) == SIF_ERR_INVALID &&
          strstr(why, "not a setting; known: fft_wisdom_dir,") == why &&
          strstr(why, "threads"),
    "a key close to none should list them all: '%s'", why);
  CHECK(sif_setting_check("pk_cache_enabled", "maybe", why, sizeof(why)) ==
            SIF_ERR_INVALID &&
          strstr(why, "expected"),
    "a bad flag should be refused, saying what was expected: '%s'", why);
  CHECK(sif_setting_check("scratch_directory", "$SIF_TEST_UNSET/x", NULL, 0) ==
          SIF_OK,
    "a path is not judged by variables it may not need yet");

  printf("  ok\n");
}

/*
 * The settings that act when written: log_level, any case, sets the level the
 * macros filter on; threads sets the team of the library's regions, for every
 * calling thread and without touching OpenMP's own count, is never saved,
 * and its file line is ignored; unsetting it gives OpenMP's own back.
 */
/* What the library's regions ask for, seen from a thread of its own. */
static void* threads_seen(void* out) {
  *(int*)out = sif__threads_max();
  return NULL;
}

static void test_session_settings(void) {
  printf("log_level and threads\n");

  CHECK(sif_setting_set("log_level", "ERROR") == SIF_OK, "ERROR refused");
  CHECK(sif__log_level == SIF_LOG_LEVEL_ERROR, "level %u, expected ERROR",
    sif__log_level);
  CHECK(sif_setting_set("log_level", "loud") == SIF_ERR_INVALID,
    "an unknown level should be SIF_ERR_INVALID");
  CHECK(sif_setting_set("log_level", NULL) == SIF_OK, "unset refused");
  CHECK(sif__log_level == SIF_LOG_LEVEL_INFO ||
          getenv("SIF_LOG_LEVEL") != NULL,
    "an unset log_level should read as info, got %u", sif__log_level);
  CHECK(sif_setting_set("log_level", "warning") == SIF_OK, "warning refused");

  CHECK(sif_setting_set("threads", "0") == SIF_ERR_INVALID,
    "0 threads should be SIF_ERR_INVALID");
  CHECK(sif_setting_save("threads", "2") == SIF_ERR_INVALID,
    "threads should not be saved");
#ifdef _OPENMP
  const int before = omp_get_max_threads();
  CHECK(sif_setting_set("threads", "3") == SIF_OK, "3 threads refused");
  CHECK(sif__threads_max() == 3, "threads: the library asks for %d, not 3",
    sif__threads_max());
  CHECK(omp_get_max_threads() == before,
    "threads: OpenMP's own count changed to %d (was %d)",
    omp_get_max_threads(), before);
  pthread_t other;
  int seen = 0;
  CHECK(pthread_create(&other, NULL, threads_seen, &seen) == 0 &&
          pthread_join(other, NULL) == 0 && seen == 3,
    "threads: another thread's regions ask for %d, not 3", seen);
  CHECK(strcmp(sif_setting_get("threads", ""), "3") == 0,
    "threads should read 3, got %s", sif_setting_get("threads", ""));
  CHECK(sif_setting_set("threads", NULL) == SIF_OK, "unset refused");
  CHECK(omp_get_max_threads() == before,
    "unset threads: OpenMP has %d, expected its own %d back",
    omp_get_max_threads(), before);
  char own[16];
  snprintf(own, sizeof(own), "%d", before);
  CHECK(strcmp(sif_setting_get("threads", ""), own) == 0,
    "unset threads should read as OpenMP's %s, got %s", own,
    sif_setting_get("threads", ""));
#endif

  /* A threads line in the file is ignored, and the file keeps no such line
   * once rewritten. */
  const char* home = "sif_session_test";
  char cfg[128];
  snprintf(cfg, sizeof(cfg), "%s/config", home);
  sif_system_finalise();
  mkdir(home, 0777);
  FILE* f = fopen(cfg, "w");
  CHECK(f != NULL, "cannot write %s", cfg);
  if (!f)
    return;
  fputs("threads = 2\nlog_level = error\n", f);
  fclose(f);
  setenv("SIF_HOME", home, 1);
#ifdef _OPENMP
  char unset[16];
  snprintf(unset, sizeof(unset), "%d", omp_get_max_threads());
  CHECK(strcmp(sif_setting_get("threads", "x"), unset) == 0,
    "a threads line in the file should be ignored, got %s",
    sif_setting_get("threads", "x"));
#endif
  /* Commented out at once, not at the next save. */
  char now[4096];
  read_text(cfg, now, sizeof(now));
  static const char* const disabled =
    "# threads = 2  # for each process: SIF_THREADS or sif_setting_set()";
  CHECK(file_has_line(now, disabled),
    "a threads line should be commented out as the file is read:\n%s", now);
  CHECK(strcmp(sif_setting_get("log_level", "x"), "error") == 0,
    "log_level from the file should read");
  CHECK(sif__log_level == SIF_LOG_LEVEL_ERROR,
    "log_level from the file should set the level, got %u", sif__log_level);
  CHECK(sif_setting_save("fft_tuning_max_gib", "3") == SIF_OK, "save failed");

  /* A hand edit is read on reload; what this process set stays. */
  CHECK(sif_setting_set("cache_max_age_days", "9") == SIF_OK, "set failed");
  f = fopen(cfg, "a");
  if (f) {
    fputs("log_level = debug\nfft_tuning_max_gib = 6\n", f);
    fclose(f);
  }
  CHECK(sif_settings_reload() == SIF_OK, "reload failed");
  CHECK(sif__setting_number("fft_tuning_max_gib") == 6.0,
    "reload: fft_tuning_max_gib = %g, expected the file's 6",
    sif__setting_number("fft_tuning_max_gib"));
  CHECK(sif__log_level == SIF_LOG_LEVEL_DEBUG,
    "reload: level %u, expected the file's debug", sif__log_level);
  CHECK(sif__setting_number("cache_max_age_days") == 9.0,
    "reload: cache_max_age_days = %g, expected this process's 9",
    sif__setting_number("cache_max_age_days"));
  CHECK(sif_setting_set("cache_max_age_days", NULL) == SIF_OK, "unset failed");
  CHECK(sif_setting_save("log_level", "error") == SIF_OK, "save failed");
  CHECK(sif_setting_save("fft_tuning_max_gib", "3") == SIF_OK, "save failed");

  sif_system_finalise();
  unsetenv("SIF_HOME");
  char text[4096] = {0};
  f = fopen(cfg, "r");
  if (f) {
    size_t n = fread(text, 1, sizeof(text) - 1, f);
    text[n] = '\0';
    fclose(f);
  }
  CHECK(!strstr(text, "\nthreads =") && strncmp(text, "threads =", 9) != 0,
    "threads should not be written to the file:\n%s", text);
  CHECK(file_has_line(text, disabled),
    "the commented-out line should survive a save:\n%s", text);
  CHECK(file_has_line(text, "log_level = error"),
    "the file's log_level should be kept");
  remove(cfg);
  rmdir(home);

  CHECK(test_configure("warning", false) == 0, "settings refused");
  printf("  ok\n");
}

/* --- settings from several threads --- */

typedef struct {
  int bad; /* reads that were neither value written */
} reader_t;

static int readers_stop = 0;

static void* settings_reader(void* arg) {
  reader_t* r = arg;
  char dir[SIF__SETTING_CAP];
  while (!__atomic_load_n(&readers_stop, __ATOMIC_ACQUIRE)) {
    const double v = sif__setting_number("fft_tuning_max_gib");
    if (v != 2.0 && v != 4.0)
      r->bad++;
    if (sif__setting_copy("fft_tuning_max_gib", dir, sizeof(dir)) != SIF_OK ||
        (strcmp(dir, "2") != 0 && strcmp(dir, "4") != 0))
      r->bad++;
    if (sif__setting_directory("scratch_directory", dir, sizeof(dir)) !=
        SIF_OK)
      r->bad++;
  }
  return NULL;
}

/*
 * Reads from several threads while another writes and reloads: each read is
 * one of the values written, never a torn one, and nothing reads a table a
 * reload has freed.
 */
static void test_settings_threads(void) {
  printf("settings from several threads\n");
  CHECK(sif_setting_set("fft_tuning_max_gib", "2") == SIF_OK, "set failed");

  enum { N_READERS = 4 };
  pthread_t readers[N_READERS];
  reader_t r[N_READERS] = {{0}};
  __atomic_store_n(&readers_stop, 0, __ATOMIC_RELAXED);
  int started = 0;
  for (; started < N_READERS; started++)
    if (pthread_create(&readers[started], NULL, settings_reader,
          &r[started]) != 0)
      break;
  CHECK(started == N_READERS, "only %d reader threads started", started);

  for (int i = 0; i < 2000; i++) {
    CHECK(sif_setting_set("fft_tuning_max_gib", i % 2 ? "4" : "2") == SIF_OK,
      "set %d failed", i);
    if (i % 100 == 0)
      CHECK(sif_settings_reload() == SIF_OK, "reload %d failed", i);
  }
  __atomic_store_n(&readers_stop, 1, __ATOMIC_RELEASE);
  int bad = 0;
  for (int i = 0; i < started; i++) {
    pthread_join(readers[i], NULL);
    bad += r[i].bad;
  }
  CHECK(bad == 0, "%d reads were neither value written", bad);

  CHECK(sif_setting_set("fft_tuning_max_gib", NULL) == SIF_OK, "unset failed");
  printf("  ok\n");
}

static void test_version(void) {
  int major, minor, patch, end = 0;
  CHECK(sscanf(sif_version(), "%d.%d.%d%n", &major, &minor, &patch, &end) ==
            3 &&
          (sif_version()[end] == '\0' ||
            strncmp(sif_version() + end, ".dev", 4) == 0),
    "the version reads '%s'", sif_version());
}

int main(void) {
  if (test_configure("warning", false) != 0) {
    return 1;
  }

  test_version();
  test_align();
  test_array_construction();
  test_array_arange();
  test_array_reductions();
  test_array_sum_is_stable();
  test_crc32();
  test_random();
  test_sort();
  test_sort_parallel();
  test_timer();
  test_settings();
  test_settings_first_use();
  test_setting_check();
  test_session_settings();
  test_settings_threads();

  sif_system_finalise();

  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
    failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
